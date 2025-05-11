//
// Created by stloufra on 5/9/25.
//

#ifndef QUADDOUBLECOMMON_HPP
#define QUADDOUBLECOMMON_HPP

#include <TNL/Arithmetics/QuadDoubleCommon.h>


namespace TNL::Arithmetics {

template< typename T, typename U, std::enable_if_t< std::is_floating_point_v< T >, int > >
inline __cuda_callable__
constexpr rne< U >
split( T value )
{
   U high;
   U low;
   if constexpr( std::is_same_v< T, double > ) {
      U temp;
      if( value > DOUBLE_SPLIT_THRESH || value < -DOUBLE_SPLIT_THRESH ) {
         value *= 3.7252902984619140625e-09;  // 2^-28 std::numlims
         temp = DOUBLE_SPLITTER * value;
         high = temp - ( temp - value );
         low = value - high;
         high *= 268435456.0;  // 2^28
         low *= 268435456.0;   // 2^28
      }
      else {
         temp = DOUBLE_SPLITTER * value;
         high = temp - ( temp - value );
         low = value - high;
      }
      return { high, low };
   }
   else if constexpr( std::is_same_v< T, float > ) {
      U temp;
      if( value > FLOAT_SPLIT_THRESH || value < -FLOAT_SPLIT_THRESH ) {
         value *= 1.220703125e-04F;  // 2^-13
         temp = FLOAT_SPLITTER * value;
         high = temp - ( temp - value );
         low = value - high;
         high *= 8192.0F;  // 2^13
         low *= 8192.0F;   // 2^13
      }
      else {
         temp = FLOAT_SPLITTER * value;
         high = temp - ( temp - value );
         low = value - high;
      }
      return { high, low };
   }
   //TODO: HALF
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > >
__cuda_callable__
constexpr inline rne< T >
quick_two_sum( T a, T b )
{
   T s = a + b;
   T err = b - ( s - a );
   return { s, err };
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > >
__cuda_callable__
constexpr inline rne< T >
quick_two_diff( T a, T b )
{
   T s = a - b;
   T err = ( a - s ) - b;
   return { s, err };
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > >
__cuda_callable__
constexpr inline rne< T >
two_sum( T a, T b )
{
   T s = a + b;
   T bb = s - a;
   T err = ( a - ( s - bb ) ) + ( b - bb );
   return { s, err };
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > >
__cuda_callable__
constexpr inline rne< T >
two_diff( T a, T b )
{
   T s = a - b;
   T bb = s - a;
   T err = ( a - ( s - bb ) ) - ( b + bb );
   return { s, err };
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > >
__cuda_callable__
constexpr inline rne< T >
two_prod( T a, T b )
{
   T a_hi;
   T a_lo;
   T b_hi;
   T b_lo;
   T p = a * b;
   auto sp = split( a );
   a_hi = sp.sum;
   a_lo = sp.error;
   auto sp2 = split( b );
   b_hi = sp2.sum;
   b_lo = sp2.error;
   T err = ( ( a_hi * b_hi - p ) + a_hi * b_lo + a_lo * b_hi ) + a_lo * b_lo;
   return { p, err };
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > >
__cuda_callable__
constexpr rne< T >
two_sqr( T a )
{
   T hi;
   T lo;
   T q = a * a;
   auto sp = split( a );
   hi = sp.sum;
   lo = sp.error;
   T err = ( ( hi * hi - q ) + 2.0F * hi * lo ) + lo * lo;
   return { q, err };
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > >
__cuda_callable__
inline constexpr T
nint( T d )
{
   if( d == std::floor( d ) )
      return d;
   return std::floor( d + 0.5F );
}

template< typename T, std::enable_if_t< std::is_floating_point_v< T >, int > >
__cuda_callable__
inline constexpr T
aint( T d )
{
   return ( d >= 0.0F ) ? std::floor( d ) : std::ceil( d );
}

}  // namespace TNL::Arithmetics

#endif  //QUADDOUBLECOMMON_HPP
